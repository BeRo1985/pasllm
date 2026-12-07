(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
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
unit PasLLM.Arch.ACEStep.Turbo.Codec;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend,PasLLM.Arch.ACEStep.Condition,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.ACEStep.Turbo.Sampler,PasLLM.Arch.Qwen3.Stack;

// Projects and quantizes audio codes for decoder conditioning.
type { TPasLLMTurboCodec }
     TPasLLMTurboCodec=class(TPasLLMACEStepCondition)
      private
       fWindow:TPasLLMInt32;
       procedure WindowTrace(const aName:string;const aRows,aWidth:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray);
       function CodecProject(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32;
                             const aShape:array of TPasLLMInt64):TPasLLMFloatDynamicArray;
       function DecodeLevels(const aCodes:TPasLLMFloatDynamicArray;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
      protected
       fTrace:TPasLLMTurboTrace;
       procedure Emit(const aName:string;const aShape:array of TPasLLMInt64;const aValues:TPasLLMFloatDynamicArray);
       function Weights(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Hints(const aSource,aSilence:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function CodeHints(const aIndices:TPasLLMInt32DynamicArray;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aCheckpoint:string;const aLayers:TPasLLMCondLayers;const aComparison:TPasLLMCondLayers=nil;
                          const aDeviceLayers:TPasLLMInt32=TPasLLMOffload.AllLayers);
       destructor Destroy; override;
       function DecodeCodes(const aIndices:TPasLLMInt32DynamicArray;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
     end;

implementation

uses Math;

// Quantization levels in each dimension of the finite scalar code.
const FSQDimensions=6;
      TurboFSQLevels:array[0..FSQDimensions-1] of TPasLLMInt32=
       (
        8,
        8,
        8,
        5,
        5,
        5
       );

{ TPasLLMTurboCodec }

constructor TPasLLMTurboCodec.Create(const aCheckpoint:string;const aLayers,aComparison:TPasLLMCondLayers;const aDeviceLayers:TPasLLMInt32);
begin
 inherited Create('',aCheckpoint,aLayers,aComparison,aDeviceLayers);
end;

destructor TPasLLMTurboCodec.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMTurboCodec.Emit(const aName:string;const aShape:array of TPasLLMInt64;const aValues:TPasLLMFloatDynamicArray);
begin
 if assigned(fTrace) then begin
  fTrace(aName,aShape,aValues);
 end;
end;

// Load the named weight tensor and check its shape.
function TPasLLMTurboCodec.Weights(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
var Param:TPasLLMSafeTensorsTensor;
    Index:TPasLLMInt32;
begin

 Param:=EncoderFile.Find(aName);

 if ((not assigned(Param)) or (length(Param.Shape)<>length(aShape))) or
    (not (Param.DataType in [TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.F32])) then begin
  raise EArgumentException.Create('Invalid turbo weight '+aName);
 end;

 // Check the dimensions expected by the codec projection.
 for Index:=0 to length(aShape)-1 do begin
  if Param.Shape[Index]<>aShape[Index] then begin
   raise EArgumentException.Create('Invalid turbo dimensions for '+aName);
  end;
 end;

 result:=Param.ReadAsFloats;

end;

procedure TPasLLMTurboCodec.WindowTrace(const aName:string;const aRows,aWidth:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray);
begin
 Emit(aName,[aRows div fWindow,fWindow,aWidth],aValues);
end;

function TPasLLMTurboCodec.CodecProject(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32;
                                        const aShape:array of TPasLLMInt64):TPasLLMFloatDynamicArray;
begin
 result:=Stage(ExecutionFor(-1,24),EncoderFile,aName,TPasLLMCondStage.Project,aInput,nil,aWidth,aOutputs,nil,false,0);
 Emit(aName,aShape,result);
end;

// Encode source features as quantized conditioning hints.
function TPasLLMTurboCodec.Hints(const aSource,aSilence:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
// Checkpoint namespace of the tokenizer attention pooler.
const Pool='tokenizer.attention_pooler';
      Quant='tokenizer.quantizer';
var Frames,Groups,Pad,Group,Axis,Digit,Basis,Code,Index:TPasLLMInt32;
    Values,Expanded,Special,Pooled,Bounded,Codes,Indices:TPasLLMFloatDynamicArray;
    Clamp,Scale,Level:TPasLLMFloat;
    Trace:TPasLLMCondTrace;

begin

 // Pad the last five-frame window with the beginning of the silence latent.
 Frames:=length(aSource) div 64;
 Groups:=((Frames-1) div 5)+1;
 Pad:=(Groups*5)-Frames;

 if length(aSilence)<(Pad*64) then begin
  raise EArgumentException.Create('Missing silence frames for the acoustic tokenizer');
 end;

 Values:=copy(aSource);
 SetLength(Values,CondCount(Groups*5,64));

 if Pad>0 then begin
  Move(aSilence[0],Values[Frames*64],(Pad*64)*SizeOf(TPasLLMFloat));
 end;

 // Project the grouped acoustic features into the quantizer.
 Values:=CodecProject('tokenizer.audio_acoustic_proj',Values,64,2048,[1,Groups,5,2048]);
 Values:=CodecProject(Pool+'.embed_tokens',Values,2048,2048,[1,Groups,5,2048]);
 Special:=Weights(Pool+'.special_token',[1,1,2048]);
 SetLength(Expanded,CondCount(Groups*6,2048));

 for Group:=0 to Groups-1 do begin
  Move(Special[0],Expanded[Group*12288],2048*SizeOf(TPasLLMFloat));
  Move(Values[Group*10240],Expanded[(Group*12288)+2048],10240*SizeOf(TPasLLMFloat));
 end;

 Trace:=nil;

 if assigned(fTrace) then begin
  Trace:=WindowTrace;
 end;

 fWindow:=6;
 Values:=Stack(EncoderFile,Pool+'.',Pool+'.',Expanded,2048,2,nil,false,Trace,fWindow);
 SetLength(Pooled,CondCount(Groups,2048));

 for Group:=0 to Groups-1 do begin
  Move(Values[Group*12288],Pooled[Group*2048],2048*SizeOf(TPasLLMFloat));
 end;

 Emit(Pool,[1,Groups,2048],Pooled);

 // Residual FSQ with one codebook uses symmetric levels and mixed-radix indices.
 Values:=CodecProject(Quant+'.project_in',Pooled,2048,6,[1,Groups,6]);

 SetLength(Bounded,length(Values));
 SetLength(Codes,length(Values));
 SetLength(Indices,Groups);

 for Group:=0 to Groups-1 do begin

  Basis:=1;
  Code:=0;

  for Axis:=0 to 5 do begin
   Index:=(Group*6)+Axis;
   Level:=TurboFSQLevels[Axis]-1;
   Clamp:=1.0+(1.0/Level);
   Bounded[Index]:=tanh(TPasLLMDouble(Values[Index]/Clamp))*Clamp;
   Scale:=2.0/Level;
   Digit:=floor(((Level*(min(1.0,max(-1.0,Bounded[Index]))+1.0))*0.5)+0.5);
   Codes[Index]:=(Scale*Digit)-1.0;
   inc(Code,Basis*Digit);
   Basis:=Basis*TurboFSQLevels[Axis];
  end;

  Indices[Group]:=Code;

 end;

 Emit(Quant+'.layers.0.input',[1,Groups,6],Bounded);
 Emit(Quant+'.layers.0.quantized',[1,Groups,6],Codes);
 Emit(Quant+'.layers.0.indices',[1,Groups],Indices);
 result:=DecodeLevels(Codes,Frames);

end;

// Recover the individual finite-scalar levels encoded by a code index.
function TPasLLMTurboCodec.DecodeLevels(const aCodes:TPasLLMFloatDynamicArray;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Values,Special,Expanded:TPasLLMFloatDynamicArray;
    Groups,Group,Row,Axis:TPasLLMInt32;
    Trace:TPasLLMCondTrace;
begin

 Groups:=length(aCodes) div 6;
 Values:=CodecProject('tokenizer.quantizer.project_out',aCodes,6,2048,[1,Groups,2048]);

 // Repeat each projected code five times and add the learned position tokens.
 Values:=CodecProject('detokenizer.embed_tokens',Values,2048,2048,[1,Groups,2048]);
 Special:=Weights('detokenizer.special_tokens',[1,5,2048]);
 SetLength(Expanded,CondCount(Groups*5,2048));

 for Group:=0 to Groups-1 do begin
  for Row:=0 to 4 do begin
   for Axis:=0 to 2047 do begin
    Expanded[(((Group*5)+Row)*2048)+Axis]:=Values[(Group*2048)+Axis]+Special[(Row*2048)+Axis];
   end;
  end;
 end;

 fWindow:=5;
 Trace:=nil;

 if assigned(fTrace) then begin
  Trace:=WindowTrace;
 end;

 // Decode the expanded levels through the detokenizer stack.
 Values:=Stack(EncoderFile,'detokenizer.','detokenizer.',Expanded,2048,2,nil,false,Trace,fWindow);
 result:=CodecProject('detokenizer.proj_out',Values,2048,64,[Groups,5,64]);

 Emit('detokenizer',[1,Groups*5,64],result);
 SetLength(result,CondCount(aFrames,64));

end;

// Turn external audio codes into conditioning features.
function TPasLLMTurboCodec.CodeHints(const aIndices:TPasLLMInt32DynamicArray;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Codes:TPasLLMFloatDynamicArray;
    Group,Axis,Code,Digit,Groups:TPasLLMInt32;
    Scale:TPasLLMFloat;
begin

 if aFrames<=0 then begin
  raise EArgumentException.Create('Expected a positive acoustic frame count');
 end;

 // Determine the number of code groups required by the latent sequence.
 Groups:=((aFrames-1) div 5)+1;

 if length(aIndices)<Groups then begin
  raise EArgumentException.Create('Too few 5 Hz audio codes');
 end;

 SetLength(Codes,CondCount(Groups,6));

 for Group:=0 to Groups-1 do begin

  Code:=aIndices[Group];

  if (Code<0) or (Code>=64000) then begin
   raise EArgumentException.Create('Audio code outside the FSQ codebook');
  end;

  // Recover the six scalar quantizer digits in mixed-radix order.
  for Axis:=0 to 5 do begin
   Digit:=Code mod TurboFSQLevels[Axis];
   Code:=Code div TurboFSQLevels[Axis];
   Scale:=2.0/(TurboFSQLevels[Axis]-1);
   Codes[(Group*6)+Axis]:=(Scale*Digit)-1.0;
  end;

 end;

 result:=DecodeLevels(Codes,aFrames);

end;

function TPasLLMTurboCodec.DecodeCodes(const aIndices:TPasLLMInt32DynamicArray;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 ModelLock.Acquire;
 try
  result:=CodeHints(aIndices,aFrames);
 finally
  ModelLock.Release;
 end;
end;

end.
