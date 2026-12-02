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
unit PasLLM.Loader.LFM3Config;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Loader.GGUF;

procedure LFM3GGUFConfig(const aGGUF:TPasLLMGGUF;const aText:TPasJSONItemObject);

implementation

uses Classes,SysUtils,PasLLM.Types;

procedure LFM3GGUFConfig(const aGGUF:TPasLLMGGUF;const aText:TPasJSONItemObject);
const Prefix='lfm3.';
var KV,Sliding:TPasLLMGGUFValue;
    Types:TPasJSONItemArray;
    Rope,FullRope,SlidingRope:TPasJSONItemObject;
    Layer,Count:TPasLLMInt32;
    Heads,LayerHeads,LayerCount,Width:TPasLLMInt64;

 procedure Number(const aName:string;const aValue:TPasLLMDouble);
 var Item:TPasJSONItem;
 begin
  Item:=aText.Properties[aName];
  if Item is TPasJSONItemNumber then begin
   TPasJSONItemNumber(Item).Value:=aValue;
  end else begin
   aText.Add(aName,TPasJSONItemNumber.Create(aValue));
  end;
 end;

begin

 // The first short-convolution layer has zero KV heads. Recover the actual GQA count from the attention layers.
 LayerCount:=TPasJSON.GetInt64(aText.Properties['num_hidden_layers']);
 KV:=aGGUF.FindValue(Prefix+'attention.head_count_kv');
 Sliding:=aGGUF.FindValue(Prefix+'attention.sliding_window_pattern');
 if ((LayerCount<1) or (LayerCount>high(TPasLLMInt32))) or ((not assigned(KV)) or (not assigned(Sliding))) then begin
  raise EReadError.Create('Missing LFM3 layer configuration');
 end;
 Count:=LayerCount;
 if ((KV.ValueType<>TPasLLMGGUFValueType.Arr) or (KV.Count<>Count)) or
    ((Sliding.ValueType<>TPasLLMGGUFValueType.Arr) or (Sliding.Count<>Count)) then begin
  raise EReadError.Create('Invalid LFM3 recurrent or sliding layer pattern');
 end;

 Types:=TPasJSONItemArray.Create;
 aText.Add('layer_types',Types);
 Heads:=0;
 for Layer:=0 to Count-1 do begin

  LayerHeads:=KV.IntegerItems[Layer];
  if LayerHeads=0 then begin
   Types.Add(TPasJSONItemString.Create('conv'));
  end else begin
   if (LayerHeads<0) or ((Heads>0) and (LayerHeads<>Heads)) then begin
    raise EReadError.Create('Inconsistent LFM3 key/value head counts');
   end;
   Heads:=LayerHeads;
   if Sliding.IntegerItems[Layer]<>0 then begin
    Types.Add(TPasJSONItemString.Create('sliding_attention'));
   end else begin
    Types.Add(TPasJSONItemString.Create('full_attention'));
   end;
  end;

 end;

 Number('num_key_value_heads',Heads);
 Width:=aGGUF.GetInteger(Prefix+'attention.key_length',aGGUF.GetInteger(Prefix+'rope.dimension_count'));
 Number('head_dim',Width);
 Number('norm_eps',aGGUF.GetFloat(Prefix+'attention.layer_norm_rms_epsilon',1.0e-5));
 Number('conv_L_cache',aGGUF.GetInteger(Prefix+'shortconv.l_cache'));
 Number('sliding_window',aGGUF.GetInteger(Prefix+'attention.sliding_window'));

 // The full-attention partial rotation is encoded by the rope_freqs tensor in GGUF.
 Rope:=TPasJSONItemObject.Create;
 aText.Add('rope_parameters',Rope);
 FullRope:=TPasJSONItemObject.Create;
 Rope.Add('full_attention',FullRope);
 FullRope.Add('rope_theta',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'rope.freq_base',1000000.0)));
 SlidingRope:=TPasJSONItemObject.Create;
 Rope.Add('sliding_attention',SlidingRope);
 SlidingRope.Add('rope_theta',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'rope.freq_base_swa',10000.0)));

end;

end.
