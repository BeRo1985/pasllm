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
unit PasLLM.Language.MTP;
{$i PasLLM.inc}

interface

uses PasLLM.Arch.Language,PasLLM.Loader.Language,PasLLM.Speculative.MTP;

// The caller owns the drafter. Keep the model and session weights alive while using it.
function PasLLMCreateMTPDrafter(const aFile:TPasLLMLanguageFile;
                                const aWeights:TPasLLMLanguageWeights;const aWarmUp:boolean=false):TPasLLMMTPDrafter;

implementation

uses SysUtils,PasJSON,PasLLM.Types,PasLLM.Arch.MTP,PasLLM.Arch.QwenHybrid,PasLLM.Arch.QwenFlash;

function PasLLMCreateMTPDrafter(const aFile:TPasLLMLanguageFile;
                                const aWeights:TPasLLMLanguageWeights;const aWarmUp:boolean):TPasLLMMTPDrafter;
var Head:TPasLLMMTPHeadClass;
    Instance:TPasLLMMTPHead;
    Config:TPasJSONItemObject;
    Vocabulary,Width,Streams:TPasLLMInt64;
    Previous,Hidden,Logits:TPasLLMFloatDynamicArray;
    PrivateOutput:boolean;
begin

 result:=nil;
 if (not assigned(aFile)) or (not assigned(aWeights)) then begin
  raise EArgumentException.Create('Missing MTP model or session weights');
 end;

 if TPasLLMQwenHybridMTPHead.Available(aWeights,aFile.Config) then begin
  Head:=TPasLLMQwenHybridMTPHead;
 end else if TPasLLMQwenFlashMTPHead.Available(aWeights,aFile.Config) then begin
  Head:=TPasLLMQwenFlashMTPHead;
 end else begin
  exit;
 end;

 Config:=aFile.Config.Properties['text_config'] as TPasJSONItemObject;
 if not assigned(Config) then begin
  Config:=aFile.Config;
 end;
 Vocabulary:=TPasJSON.GetInt64(Config.Properties['vocab_size']);
 if (Vocabulary<=0) or (Vocabulary>high(TPasLLMInt32)) then begin
  raise ERangeError.Create('Invalid MTP model vocabulary');
 end;

 // Flash mixes the residual streams with head-specific weights before projecting to the shared vocabulary.
 PrivateOutput:=(Head=TPasLLMQwenFlashMTPHead) or aWeights.Has('mtp.lm_head.weight');
 Instance:=Head.Create(aWeights,aFile.Config);
 if aWarmUp then begin
  try

   // Materialize the head's projections using its private KV cache, before any chat rows or RNG callbacks arrive.
   Width:=TPasJSON.GetInt64(Config.Properties['hidden_size']);
   Streams:=1;
   if Head=TPasLLMQwenFlashMTPHead then begin
    Streams:=TPasJSON.GetInt64(Config.Properties['hc_count'],4);
   end;
   if (Width<1) or (Streams<1) or (Width>((high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) div Streams)) then begin
    raise ERangeError.Create('Invalid MTP warm-up dimensions');
   end;

   SetLength(Previous,Width*Streams);
   Instance.Step(0,0,Previous,true,Hidden,Logits);

  except
   Instance.Free;
   raise;
  end;
 end;

 // The drafter takes ownership and truncates this private cache to zero on construction.
 result:=TPasLLMMTPDrafter.Create(Instance,Vocabulary,PrivateOutput);

end;

end.
