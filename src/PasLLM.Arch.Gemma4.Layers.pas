(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Arch.Gemma4.Layers;

{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.Language;

function GemmaName(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string):string;
procedure GemmaNorm(var aValues:TPasLLMFloatDynamicArray;const aScale:TPasLLMFloatDynamicArray;
                    const aWidth:TPasLLMInt32;const aEpsilon:TPasLLMDouble);
procedure GemmaRotate(var aValues:TPasLLMFloatDynamicArray;const aBase,aWidth,aPosition:TPasLLMInt32;
                      const aTheta,aFraction:TPasLLMDouble);
procedure GemmaResidual(var aValues:TPasLLMFloatDynamicArray;const aBranch:TPasLLMFloatDynamicArray;
                        const aFactor:TPasLLMFloat=1.0);
function GemmaGELU(const aValue:TPasLLMFloat):TPasLLMFloat;
function GemmaSigmoid(const aValue:TPasLLMFloat):TPasLLMFloat;
function GemmaProject(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string;
                      const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
procedure GemmaSoftmax(var aScores:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt32);

implementation

uses SysUtils,Math;

function GemmaName(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string):string;
begin
 if aWeights.GGUF then begin
  result:=aGG;
 end else begin
  result:=aHF;
 end;
end;

// Normalize each row or head, with optional learned per-channel scale.
procedure GemmaNorm(var aValues:TPasLLMFloatDynamicArray;const aScale:TPasLLMFloatDynamicArray;
                    const aWidth:TPasLLMInt32;const aEpsilon:TPasLLMDouble);
var Base,Index:TPasLLMSizeInt;
    Sum,Factor:TPasLLMDouble;
begin

 if (aWidth<=0) or ((length(aValues) mod aWidth)<>0) or
    ((length(aScale)<>0) and (length(aScale)<>aWidth)) then begin
  raise EConvertError.Create('Gemma 4 normalization shape mismatch');
 end;

 Base:=0;
 while Base<length(aValues) do begin
  Sum:=0.0;
  for Index:=0 to aWidth-1 do begin
   Sum:=Sum+sqr(aValues[Base+Index]);
  end;

  // Apply the row factor before the optional learned channel scale.
  Factor:=1.0/sqrt((Sum/aWidth)+aEpsilon);
  for Index:=0 to aWidth-1 do begin
   aValues[Base+Index]:=aValues[Base+Index]*Factor;
   if length(aScale)<>0 then begin
    aValues[Base+Index]:=aValues[Base+Index]*aScale[Index];
   end;
  end;
  inc(Base,aWidth);
 end;

end;

// Gemma's proportional RoPE leaves the tail of each half unrotated.
procedure GemmaRotate(var aValues:TPasLLMFloatDynamicArray;const aBase,aWidth,aPosition:TPasLLMInt32;
                      const aTheta,aFraction:TPasLLMDouble);
var Index,Half,Count:TPasLLMInt32;
    Phase,Sine,Cosine,FirstValue,SecondValue:TPasLLMDouble;
begin

 Half:=aWidth div 2;
 Count:=trunc(Half*aFraction);
 if (Count<0) or (Count>Half) or ((aWidth and 1)<>0) or (aTheta<=0.0) then begin
  raise EConvertError.Create('Invalid Gemma 4 rotary dimensions');
 end;

 for Index:=0 to Count-1 do begin
  Phase:=aPosition*power(aTheta,-Index/Half);
  Sine:=sin(Phase);
  Cosine:=cos(Phase);
  FirstValue:=aValues[aBase+Index];
  SecondValue:=aValues[aBase+Half+Index];
  aValues[aBase+Index]:=(FirstValue*Cosine)-(SecondValue*Sine);
  aValues[aBase+Half+Index]:=(SecondValue*Cosine)+(FirstValue*Sine);
 end;

end;

procedure GemmaResidual(var aValues:TPasLLMFloatDynamicArray;const aBranch:TPasLLMFloatDynamicArray;
                        const aFactor:TPasLLMFloat);
var Index:TPasLLMSizeInt;
begin

 if length(aValues)<>length(aBranch) then begin
  raise EConvertError.Create('Gemma 4 residual shape mismatch');
 end;
 for Index:=0 to length(aValues)-1 do begin
  aValues[Index]:=aValues[Index]+(aFactor*aBranch[Index]);
 end;

end;

function GemmaGELU(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 result:=0.5*aValue*(1.0+tanh(0.7978845608028654*aValue*(1.0+(0.044715*sqr(aValue)))));
end;

function GemmaSigmoid(const aValue:TPasLLMFloat):TPasLLMFloat;
var Exponential:TPasLLMDouble;
begin
 Exponential:=exp(-abs(aValue));
 if aValue>=0.0 then begin
  result:=1.0/(1.0+Exponential);
 end else begin
  result:=Exponential/(1.0+Exponential);
 end;
end;

// The projector stores optional clipping bounds alongside each of its linear maps.
function GemmaProject(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string;
                      const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Name,Stem:string;
    Input:TPasLLMFloatDynamicArray;

 procedure Clip(var aValues:TPasLLMFloatDynamicArray;const aPrefix:string);
 var Bounds:TPasLLMFloatDynamicArray;
     LowerBound,UpperBound:TPasLLMFloat;
     Index:TPasLLMSizeInt;
 begin

  Bounds:=aWeights.Read(Stem+aPrefix+'_min');
  LowerBound:=Bounds[0];
  Bounds:=aWeights.Read(Stem+aPrefix+'_max');
  UpperBound:=Bounds[0];

  for Index:=0 to length(aValues)-1 do begin
   aValues[Index]:=min(UpperBound,max(LowerBound,aValues[Index]));
  end;

 end;

begin

 Stem:=GemmaName(aWeights,aHF,aGG);
 Name:=Stem+'.weight';
 if (not aWeights.GGUF) and aWeights.Has(Stem+'.linear.weight') then begin
  Name:=Stem+'.linear.weight';
 end;

 if aWeights.Has(Stem+'.input_min') then begin
  Input:=copy(aInput);
  Clip(Input,'.input');
 end else begin
  Input:=aInput;
 end;

 result:=aWeights.LinearRows(Name,Input,aWidth);
 if aWeights.Has(Stem+'.output_min') then begin
  Clip(result,'.output');
 end;

end;

procedure GemmaSoftmax(var aScores:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt32);
var Index:TPasLLMInt32;
    Highest,Sum:TPasLLMDouble;
begin

 Highest:=aScores[0];
 for Index:=1 to aCount-1 do begin
  Highest:=max(Highest,aScores[Index]);
 end;

 // Subtract the largest score to keep the exponential within range.
 Sum:=0.0;
 for Index:=0 to aCount-1 do begin
  aScores[Index]:=exp(aScores[Index]-Highest);
  Sum:=Sum+aScores[Index];
 end;

 for Index:=0 to aCount-1 do begin
  aScores[Index]:=aScores[Index]/Sum;
 end;

end;

end.
